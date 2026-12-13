#include <cfloat>
#include <cmath>
#include <utility>
#include <vector>

#include <torch/script.h>

#include "NeuroEvaluate.hpp"

typedef torch::Tensor Tensor;

NNEvaluator::NNEvaluator() {
}

NNEvaluator::NNEvaluator(std::string model_path) {
    load_nn_model(model_path);
}

void NNEvaluator::load_nn_model(std::string model_path) {
    m_module = torch::jit::load(model_path, torch::kCPU);
    m_module.eval();
    m_neural_model_path = model_path;
}

/*
 * Returns the adjacency matrix of the hex grid for this board size. The
 * matrix is built once per board size. Search threads call evaluate()
 * concurrently, so the cached matrix is guarded by a mutex.
 */
Tensor NNEvaluator::adjacency_matrix(int boardsize) const {
    std::lock_guard<std::mutex> lock(m_adj_mutex);
    if (boardsize == m_adj_matrix_size)
        return m_adj_matrix;

    const int num_cells = boardsize * boardsize;
    Tensor adj = torch::zeros({num_cells, num_cells});
    auto in_board = [boardsize](int x, int y) {
        return x >= 0 && x < boardsize && y >= 0 && y < boardsize;
    };
    for (int i = 0; i < boardsize; ++i) {
        for (int j = 0; j < boardsize; ++j) {
            const std::pair<int, int> neighbours[] = {
                {i, j + 1}, {i + 1, j}, {i - 1, j}, {i, j - 1}, {i - 1, j + 1}, {i + 1, j - 1}
            };
            for (const auto &n : neighbours) {
                if (in_board(n.first, n.second))
                    adj[i * boardsize + j][n.first * boardsize + n.second] = 1;
            }
        }
    }
    m_adj_matrix = adj;
    m_adj_matrix_size = boardsize;
    return m_adj_matrix;
}

/*
 * Cell index in the network's canonical frame (see NeuroEvaluate.hpp).
 * x is the column and y the row, as in benzene::HexPointUtil.
 */
static int canonical_cell(int x, int y, benzene::HexColor toplay, int boardsize) {
    return (toplay == benzene::WHITE) ? y * boardsize + x : x * boardsize + y;
}

std::vector<torch::jit::IValue>
NNEvaluator::make_input_tensor(const benzene::bitset_t &black_stones,
                               const benzene::bitset_t &white_stones, benzene::HexColor toplay,
                               int boardsize) const {
    Tensor board_state = torch::zeros({1, boardsize * boardsize, static_cast<long>(m_input_depth)});
    board_state.select(2, EmptyPoints).fill_(1.0);
    for (int k = 0; k < boardsize * boardsize; k++) {
        const int row = k / boardsize, col = k % boardsize;
        if (col == 0 || col == boardsize - 1) board_state[0][k][ToPlayEdge] = 1.0;
        if (row == 0 || row == boardsize - 1) board_state[0][k][OpponentEdge] = 1.0;
    }

    auto place = [&](const benzene::bitset_t &stones, benzene::HexColor colour) {
        const int plane = (colour == toplay) ? ToPlayStones : OpponentStones;
        for (benzene::BitsetIterator it(stones); it; ++it) {
            if (*it < benzene::FIRST_CELL || *it >= benzene::FIRST_INVALID) continue;
            int x, y;
            benzene::HexPointUtil::pointToCoords(*it, x, y);
            const int k = canonical_cell(x, y, toplay, boardsize);
            board_state[0][k][plane] = 1.0;
            board_state[0][k][EmptyPoints] = 0.0;
        }
    };
    place(black_stones, benzene::BLACK);
    place(white_stones, benzene::WHITE);

    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(board_state);
    inputs.push_back(adjacency_matrix(boardsize));
    return inputs;
}

/*
 * Fills prob_score with move probabilities and qValues with action values
 * in [0, 1], and returns the value of the position in [0, 1] for the
 * player to move. Both vectors are indexed x * boardsize + y, as
 * MoHexPriorKnowledge reads them.
 *
 * The GNN has no action-value head, so qValues are derived from the policy
 * logits. MoHex uses them only for leaf nodes that have not been expanded.
 */
float NNEvaluator::evaluate(const benzene::bitset_t &black, const benzene::bitset_t &white, benzene::HexColor toplay,
                            std::vector<float> &prob_score, std::vector<float> &qValues, int boardsize) const {
    c10::InferenceMode inference_guard;
    const std::vector<torch::jit::IValue> inputs = make_input_tensor(black, white, toplay, boardsize);
    Tensor output = m_module.forward(inputs).toTensor()[0].contiguous();
    const float *logits = output.data_ptr<float>();
    float value_estimate = output[-1].item<float>();

    float max_logit = -FLT_MAX;
    std::vector<int> empty_points;
    for (int x = 0; x < boardsize; x++) {
        for (int y = 0; y < boardsize; y++) {
            const int i = x * boardsize + y;
            const float logit = logits[canonical_cell(x, y, toplay, boardsize)];
            const size_t point = benzene::HexPointUtil::coordsToPoint(x, y);
            prob_score[i] = 0.0;
            if (black.test(point) || white.test(point))
                continue;
            empty_points.push_back(i);
            max_logit = std::max(max_logit, logit);
            qValues[i] = (logit + 1.0f) / 2.0f;
            prob_score[i] = logit;
        }
    }

    // Softmax over the empty cells.
    float sum = 0.0;
    for (int i : empty_points) {
        prob_score[i] = std::exp(prob_score[i] - max_logit);
        sum += prob_score[i];
    }
    for (int i : empty_points) {
        prob_score[i] /= sum;
        prob_score[i] = static_cast<float>((1.0 - m_q_weight_to_p) * prob_score[i]
                                           + m_q_weight_to_p * (1.0 - qValues[i]));
    }

    return (1.0f + value_estimate) / 2.0f;
}
