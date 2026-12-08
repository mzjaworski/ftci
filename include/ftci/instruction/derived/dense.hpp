//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_DENSE_HPP
#define FTCI_DENSE_HPP

#include "../../utils/activation_function.hpp"
#include "../instruction.hpp"

namespace mz::ftci::instruction {

    /**
     * @brief applies an affine map and elementwise activation to each sample.
     *
     * for sample @f$t@f$, let @f$x[t]@f$ contain the selected input values followed
     * by the working values. the result vector is
     * @f[ y[t] = \phi(w x[t] + b). @f]
     * the activation @f$\phi@f$ acts elementwise. result entries are ordered by
     * output destination first, then working destination.
     *
     * @par operands
     * input read count, working read count, output write count, working write
     * count, then parameter row.
     * the register lists follow in this order
     * working destinations, output destinations, working sources, input sources.
     * each list reserves as many operand slots as its constructor limit.
     * counts use the integer part of the operand's absolute value, modulo the
     * corresponding limit plus one. individual register and parameter row indices
     * use rounded absolute values and wrap within their groups.
     *
     * @par parameter row
     * store the weight matrix @f$w@f$ in row order, followed by the bias vector
     * @f$b@f$. the number of columns is the total selected source count and
     * the number of rows is the total selected destination count.
     */
    struct dense: public instruction {
        public:
            /**
             * @brief configures the register limits and transform.
             * @param max_in_reg_1 maximum number of input registers to read
             * @param max_in_reg_2 maximum number of working registers to read
             * @param max_out_reg_1 maximum number of output registers to write
             * @param max_out_reg_2 maximum number of working registers to write
             * @param activation_function activation applied after the affine map
             * @throws std::runtime_error if an activation name is unsupported
             */
            explicit dense(const std::size_t max_in_reg_1 = 2, const std::size_t max_in_reg_2 = 2, const std::size_t max_out_reg_1 = 2,
                const std::size_t max_out_reg_2 = 2, const std::string& activation_function = "tanh");

            /**
             * @brief assigns the common source index range to the destinations.
             * @param ps state containing the source and destination register ranges
             * @param opcodes operands selecting the register groups
             *
             * uses the intersection of the selected source ranges for every destination.
             */
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

            /**
             * @brief evaluates the affine map and applies the configured activation.
             * @param ps state with the selected source, parameter, and destination registers
             * @param opcodes operands in the order listed in the class documentation
             *
             * adds results to output registers and replaces working register values.
             * returns immediately if there are no selected sources or destinations.
             */
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

            /**
             * @brief records selected input and output registers and the parameter count.
             * @param ps state whose statistics receive the counts
             * @param opcodes operands selecting the register counts
             *
             * the data store increment is the product of the selected source and
             * destination counts, plus one bias per selected destination.
             */
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

            /**
             * @brief reports the number of parameter scalars for the configured limits.
             * @return the configured destination count times the configured source count,
             * plus one bias per configured destination
             */
            std::size_t memory_budget() const override;

        private:
            mz::ftci::utils::activation_function::value_type activation_function;
            std::size_t max_in_reg_1;
            std::size_t max_in_reg_2;
            std::size_t max_out_reg_1;
            std::size_t max_out_reg_2;
    };

}

#endif
