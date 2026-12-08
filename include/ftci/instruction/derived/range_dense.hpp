//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_RANGE_DENSE_HPP
#define FTCI_RANGE_DENSE_HPP

#include "../../utils/activation_function.hpp"
#include "../instruction.hpp"

namespace mz::ftci::instruction {

    /**
     * @brief applies the transform of @ref dense "dense" to contiguous register ranges.
     *
     * @par operands
     * a count and starting index for each of the input reads, working reads,
     * output writes, and working writes, followed by the parameter row.
     * each pair uses the integer parts of the absolute operands. the count wraps
     * modulo its limit plus one, and zero skips the group. successive indices
     * within a group wrap at the end of that register group.
     *
     * the affine map, activation, and parameter packing follow @ref dense "dense".
     * the parameter row index uses the rounded absolute value and wraps within
     * the data store.
     */
    struct range_dense: public instruction {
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
            explicit range_dense(const std::size_t max_in_reg_1 = 2, const std::size_t max_in_reg_2 = 2, const std::size_t max_out_reg_1 = 2,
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
