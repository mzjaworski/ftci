//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_CONTEXT_HPP
#define FTCI_CONTEXT_HPP

#include "instruction_set.hpp"
#include "program_state.hpp"

namespace mz::ftci::interpreter {

    /**
     * @brief configures the instructions and register counts for an interpreter.
     *
     * a program consists of instruction selectors followed by operand slots.
     * each record takes one selector plus the largest registered operand budget.
     * pad shorter operand lists before the next selector. the instruction receives
     * only its own operands. the final record needs enough values for its own
     * operand budget.
     */
    class context {
        public:
            /**
             * @brief sets the working and output register counts for fresh states.
             * @param gpr_count number of working registers in a fresh program state
             * @param or_count number of output registers in a fresh program state
             */
            context(const int32_t gpr_count, const int32_t or_count);

            /**
             * @brief appends an instruction so its registration index can select it.
             * @param instruction instruction to register
             * @return this context
             */
            context& add_instruction(const std::shared_ptr<mz::ftci::instruction::instruction>& instruction);

            /**
             * @brief returns the available instructions in registration order.
             * @return reference to the registered instruction list
             */
            [[nodiscard]] const std::vector<std::shared_ptr<mz::ftci::instruction::instruction>>& get_instructions() const;

            /**
             * @brief runs a program in the supplied state from its current counter.
             * @param opcodes instruction selectors and operands
             * @param program_state state to update during execution
             * @return the supplied state after execution stops
             * @throws std::invalid_argument if the context has no instructions or
             * the largest operand budget is zero
             *
             * if the program ends before all operands for the selected instruction
             * are available, execution returns after reading the selector and
             * before running the instruction.
             */
            [[nodiscard]] std::shared_ptr<mz::ftci::interpreter::program_state> interpret(const std::vector<float>& opcodes, const std::shared_ptr<mz::ftci::interpreter::program_state>& program_state) const;

            /**
             * @brief runs a program with fresh registers and a counter starting at zero.
             * @param opcodes instruction selectors and operands
             * @param input tensor whose first dimension indexes input registers
             * @param data optional tensor whose first dimension indexes data store rows
             * @return the resulting state, including the output registers
             *
             * working and output registers start with zeros and use the shape,
             * dtype, and device of an input register. without supplied data,
             * the data store contains a single row of one zero.
             */
            [[nodiscard]] std::shared_ptr<mz::ftci::interpreter::program_state> interpret(const std::vector<float>& opcodes, const torch::Tensor& input, const std::optional<torch::Tensor>& data = {}) const;

        private:
            instruction_set is;
            int32_t gpr_count;
            int32_t or_count;

    };

}

#endif
