//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_WINDOW_RNN_HPP
#define FTCI_WINDOW_RNN_HPP

#include "../instruction.hpp"

namespace mz::ftci::instruction {

    /**
     * @brief runs an elman recurrent network over each trailing history window.
     *
     * each window ends at the current sample. zeros pad the start of the sequence
     * and initialize each layer's hidden state independently for each window.
     * at position @f$s@f$ within a window, layer @f$\ell@f$ computes
     * @f[
     * h_{\ell,s} = \phi\left(w_{\ell,\mathrm{in}} z_{\ell,s} +
     *     w_{\ell,\mathrm{rec}} h_{\ell,s-1} +
     *     b_{\ell,\mathrm{in}} + b_{\ell,\mathrm{rec}}\right).
     * @f]
     * the first layer's input @f$z_{\ell,s}@f$ contains the source register values.
     * later layers take the preceding layer's state at position @f$s@f$.
     * the final state of the last layer supplies one value per destination channel,
     * for each window. the hidden size equals the selected destination count.
     *
     * @par operands
     * four register counts as in @ref dense "dense", followed by history length,
     * layer count, parameter row, and the same register lists. the history and
     * layer operands use the integer parts of their absolute values modulo the
     * corresponding limit plus one, with a minimum of one.
     *
     * @par parameter row
     * for each layer, store the input weight matrix, recurrent weight matrix,
     * input bias vector, and recurrent bias vector, in that order. flatten
     * matrices in row order. the input weight matrix has one row per hidden unit
     * and one column per source channel in the first layer, or per hidden unit
     * in later layers. the recurrent matrix is square with one row per hidden unit.
     * the two bias vectors each have one entry per hidden unit.
     */
    struct window_rnn: public instruction {
        public:
            /**
             * @brief configures the register limits and transform.
             * @param max_in_reg_1 maximum number of input registers to read
             * @param max_in_reg_2 maximum number of working registers to read
             * @param max_out_reg_1 maximum number of output registers to write
             * @param max_out_reg_2 maximum number of working registers to write
             * @param max_history maximum samples per window, with a minimum limit of one
             * @param max_layers maximum recurrent layers, with a minimum limit of one
             * @param max_batch_size maximum windows evaluated together, with a minimum limit of one
             * @param dropout probability in [0, 1] of dropping outputs passed between recurrent layers during execution
             * @param activation_function recurrent activation, either `tanh` or `relu`
             * @throws std::invalid_argument if the dropout probability is outside [0, 1]
             * @throws std::runtime_error if the activation name is unsupported
             */
            explicit window_rnn(const std::size_t max_in_reg_1 = 2, const std::size_t max_in_reg_2 = 2, const std::size_t max_out_reg_1 = 2,
                const std::size_t max_out_reg_2 = 2, const std::size_t max_history = 100, const std::size_t max_layers = 3, const std::size_t max_batch_size = 5120,
                const double dropout = 0.0, const std::string& activation_function = "tanh");

            /**
             * @brief evaluates the recurrence and writes the last state per window.
             * @param ps state with the selected source, parameter, and destination registers
             * @param opcodes operands in the order listed in the class documentation
             *
             * adds results to output registers and replaces working register values.
             * returns immediately if there are no selected sources or destinations.
             */
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

            /**
             * @brief assigns the common source index range to the destinations.
             * @param ps state containing the source and destination register ranges
             * @param opcodes operands selecting the register groups and history length
             *
             * intersects the source bounds and advances the lower sample bound
             * by the history length minus one. the upper sample bound is retained.
             */
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

            /**
             * @brief records selected input and output registers and the parameter count.
             * @param ps state whose statistics receive the counts
             * @param opcodes operands selecting the register counts and layer count
             *
             * the data store increment is @f$h(m+h+2) + (l-1)h(2h+2)@f$, where @f$m@f$ is the
             * selected source count, @f$h@f$ the selected destination count, and @f$l@f$
             * the selected layer count.
             */
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

            /**
             * @brief reports the number of parameter scalars for the configured limits.
             * @return @f$h(m+h+2) + (l-1)h(2h+2)@f$, where @f$m@f$ is the configured
             * source count, @f$h@f$ the configured destination count, and @f$l@f$ the
             * configured maximum number of layers
             */
            std::size_t memory_budget() const override;

        private:
            torch::nn::RNNOptions::nonlinearity_t activation_function;
            double dropout;
            std::size_t max_in_reg_1;
            std::size_t max_in_reg_2;
            std::size_t max_out_reg_1;
            std::size_t max_out_reg_2;
            std::size_t max_history;
            std::size_t max_layers;
            std::size_t max_batch_size;
    };

}

#endif
