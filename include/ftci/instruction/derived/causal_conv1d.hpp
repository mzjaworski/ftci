//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_CAUSAL_CONV1D_HPP
#define FTCI_CAUSAL_CONV1D_HPP

#include "../../utils/activation_function.hpp"
#include "../instruction.hpp"

namespace mz::ftci::instruction {

    /**
     * @brief applies a causal 1d filter with bias and an elementwise activation.
     *
     * the selected source and destination registers form the input and output
     * channels, with counts @f$c_{\mathrm{in}}@f$ and @f$c_{\mathrm{out}}@f$.
     * for kernel width @f$k@f$ and dilation @f$d@f$, the value produced for
     * destination @f$o@f$ at sample @f$t@f$ is
     * @f[
     * y_o[t] = \phi\left(b_o + \sum_{i=0}^{c_{\mathrm{in}}-1}
     *     \sum_{j=0}^{k-1} w_{o,i,j}\,x_i[t-d(k-1-j)]\right).
     * @f]
     * here @f$x_i@f$ is source channel @f$i@f$, @f$b_o@f$ is the destination
     * bias, and @f$\phi@f$ is the configured activation. the filter uses
     * cross-correlation order, so tap zero multiplies the oldest sample and
     * tap @f$k-1@f$ multiplies the current sample.
     *
     * left padding extends each source by @f$d(k-1)@f$ zeros. with stride one,
     * each destination sequence has the same length as the source sequences.
     * every term in the sum uses a sample at or before @f$t@f$.
     *
     * @par operands
     * the first seven operands are the input read count, working read count,
     * output write count, working write count, kernel width, dilation, and
     * parameter row. the remaining operands list working destinations, output
     * destinations, working sources, and input sources, in that order. each
     * list reserves as many slots as its constructor limit.
     *
     * the counts, width, and dilation use the integer part of the operand's
     * absolute value. each count wraps modulo its limit plus one. kernel width
     * wraps modulo `max_kernel + 1` and has a minimum of three. dilation wraps
     * modulo the resolved width minus one, is capped at `max_dilation`, and
     * has a minimum of one. the parameter row and register indices use rounded
     * absolute values and wrap within their register groups.
     *
     * @par parameter row
     * store @f$c_{\mathrm{out}} c_{\mathrm{in}} k@f$ kernel weights in destination,
     * source, then tap order, followed by @f$c_{\mathrm{out}}@f$ biases. the tap
     * index varies fastest. input sources precede working sources, and output
     * destinations precede working destinations.
     */
    struct causal_conv1d: public instruction {
        public:
            /**
             * @brief sets the register, kernel, dilation, and activation options.
             * @param max_in_reg_1 maximum number of input registers to read
             * @param max_in_reg_2 maximum number of working registers to read
             * @param max_out_reg_1 maximum number of output registers to write
             * @param max_out_reg_2 maximum number of working registers to write
             * @param max_kernel kernel width limit used to decode the width operand
             * and calculate the memory budget
             * @param max_dilation cap on the spacing between taps before applying
             * the minimum dilation of one
             * @param activation_function activation after convolution. accepted
             * names are `none`, `relu`, `tanh`, `mish`, and `prelu`
             * @throws std::runtime_error if the activation name is unsupported
             */
            explicit causal_conv1d(const std::size_t max_in_reg_1 = 2, const std::size_t max_in_reg_2 = 2, const std::size_t max_out_reg_1 = 2,
                const std::size_t max_out_reg_2 = 2, const std::size_t max_kernel = 100, const std::size_t max_dilation = 10, const std::string& activation_function = "tanh");

            /**
             * @brief evaluates the filter, bias, and activation for the selected channels.
             * @param ps state containing the source registers, parameter row, and
             * destination registers
             * @param opcodes operands in the order listed in the class documentation
             *
             * adds results to output registers and replaces values in working
             * registers. returns immediately if there are no selected sources or
             * destinations.
             */
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

            /**
             * @brief assigns the intersection of the selected source ranges to each destination.
             * @param ps state containing the source and destination register ranges
             * @param opcodes operands that select the source and destination registers
             */
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

            /**
             * @brief records input and output register accesses and parameter reads.
             * @param ps state whose statistics receive the counts
             * @param opcodes operands that select the register counts and kernel width
             *
             * increments the input and output counters by the selected counts in
             * those groups. the data store counter counts scalar weights and biases
             * once per call. returns immediately if there are no selected sources or
             * destinations.
             */
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

            /**
             * @brief reports the parameter row size for the configured limits.
             * @return the number of scalar kernel weights and biases
             *
             * the budget is the product of the source count, destination count,
             * and `max_kernel`, plus one bias per destination. source and destination
             * counts include the respective working registers.
             */
            std::size_t memory_budget() const override;

        private:
            mz::ftci::utils::activation_function::value_type activation_function;
            std::size_t max_in_reg_1;
            std::size_t max_in_reg_2;
            std::size_t max_out_reg_1;
            std::size_t max_out_reg_2;
            std::size_t max_kernel;
            std::size_t max_dilation;
            std::size_t stride;
    };

}

#endif
