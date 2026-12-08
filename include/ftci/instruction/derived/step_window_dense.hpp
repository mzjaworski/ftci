//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_STEP_WINDOW_DENSE_HPP
#define FTCI_STEP_WINDOW_DENSE_HPP

#include "../../utils/activation_function.hpp"
#include "../instruction.hpp"

namespace mz::ftci::instruction {

    /**
     * @brief applies a windowed affine map with parameters selected by execution count.
     *
     * the transform and parameter layout follow @ref window_dense "window_dense".
     * the number of instructions already executed selects the data store row
     * with wrapping.
     *
     * @par operands
     * four register counts, window length, and the register lists. these use
     * the encoding and order described in @ref window_dense "window_dense".
     */
    struct step_window_dense: public instruction {
        public:
            /**
             * @brief configures the register limits and transform.
             * @param max_in_reg_1 maximum number of input registers to read
             * @param max_in_reg_2 maximum number of working registers to read
             * @param max_out_reg_1 maximum number of output registers to write
             * @param max_out_reg_2 maximum number of working registers to write
             * @param max_window maximum number of samples in a window
             * @param dropout probability of dropping each input value before windowing
             * @param activation_function activation applied after the affine map
             * @throws std::runtime_error if an activation name is unsupported
             */
            explicit step_window_dense(const std::size_t max_in_reg_1 = 2, const std::size_t max_in_reg_2 = 2, const std::size_t max_out_reg_1 = 2,
                const std::size_t max_out_reg_2 = 2, const std::size_t max_window = 2, const double dropout = 0.0, const std::string& activation_function = "tanh");

            /**
             * @brief assigns the common source index range to the destinations.
             * @param ps state containing the source and destination register ranges
             * @param opcodes operands selecting the register groups and window length
             *
             * intersects the source bounds and advances the lower sample bound
             * by the window length minus one. the upper sample bound is retained.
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
             * @param opcodes operands selecting the register counts and window length
             *
             * the data store increment is the product of the selected source count,
             * destination count, and window length, plus one bias per selected destination.
             */
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

            /**
             * @brief reports the number of parameter scalars for the configured limits.
             * @return the product of the configured source count, destination count,
             * and `max_window`, plus one bias per configured destination
             */
            std::size_t memory_budget() const override;

        private:
            const mz::ftci::utils::activation_function::value_type activation_function;
            const double dropout;

            const std::size_t max_window;
            const std::size_t max_in_reg_1;
            const std::size_t max_in_reg_2;
            const std::size_t max_out_reg_1;
            const std::size_t max_out_reg_2;
    };

}

#endif
