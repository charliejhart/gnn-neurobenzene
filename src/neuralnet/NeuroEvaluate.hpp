#ifndef _NEURAL_H_
#define _NEURAL_H_
#include "Hex.hpp"
#include <torch/script.h>
#include "Bitset.hpp"
#include "BitsetIterator.hpp"
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>

/*
 * The network sees the board from the view of the player to move, in the
 * format that hex-gnn-networks trains on (hexgnn/board.py):
 *   - Cells are indexed row * boardsize + column.
 *   - The player to move always connects the first and last columns.
 *     White does already; for Black the board is transposed.
 *
 * Inputs, for N = boardsize * boardsize cells:
 *   x:         float [1, N, 5], one row per cell
 *              plane 0: empty cell
 *              plane 1: stone of the player to move
 *              plane 2: stone of the opponent
 *              plane 3: cell on the first or last column (mover's edges)
 *              plane 4: cell on the first or last row (opponent's edges)
 *   adjacency: float [N, N], adjacency matrix of the hex grid
 * Output: float [1, N + 1], N policy logits followed by the value in
 * [-1, 1] for the player to move.
 */

class NNEvaluator {

public:
    std::string m_neural_model_path;
    mutable torch::jit::Module m_module;
    const static size_t m_input_depth=5;
    const static int EmptyPoints=0;
    const static int ToPlayStones=1;
    const static int OpponentStones=2;
    const static int ToPlayEdge=3;
    const static int OpponentEdge=4;
    double m_min_q_combine_weight=0.0;
    double m_q_weight_to_p=0.0;
    double m_product_propagate_weight=0.0;
public:
    NNEvaluator(std::string nn_model_path);
    NNEvaluator();

    void load_nn_model(std::string nn_model_path);
    float evaluate(const benzene::bitset_t &black, const benzene::bitset_t &white, benzene::HexColor toplay,
                   std::vector<float> &pScore, std::vector<float> &qValues, int boardsize) const;
    std::vector<torch::jit::IValue> make_input_tensor(const benzene::bitset_t &black_stones, const benzene::bitset_t &white_stones,
                                                      benzene::HexColor toplay, int boardsize) const;
private:
    torch::Tensor adjacency_matrix(int boardsize) const;

    mutable std::mutex m_adj_mutex;
    mutable torch::Tensor m_adj_matrix;
    mutable int m_adj_matrix_size=0;
};

#endif
