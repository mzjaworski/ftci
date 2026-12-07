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

    class context {
        public:
            context(const int32_t gpr_count, const int32_t or_count);

            /**
            * Registers new instruction valid within this context
            */
            context& add_instruction(const std::shared_ptr<mz::ftci::instruction::instruction>& instruction);

            /**
             * returns all instructions registered within this context
             */
            [[nodiscard]] const std::vector<std::shared_ptr<mz::ftci::instruction::instruction>>& get_instructions() const;

            /**
            * Interprets passed vector of opcodes as a program operating on supplied program_state
            */
            [[nodiscard]] std::shared_ptr<mz::ftci::interpreter::program_state> interpret(const std::vector<float>& opcodes, const std::shared_ptr<mz::ftci::interpreter::program_state>& program_state) const;

            /**
            * Interprets passed vector of opcodes as a program operating on supplied input tensor with optional external data
            */
            [[nodiscard]] std::shared_ptr<mz::ftci::interpreter::program_state> interpret(const std::vector<float>& opcodes, const torch::Tensor& input, const std::optional<torch::Tensor>& data = {}) const;

        private:
            instruction_set is;
            int32_t gpr_count;
            int32_t or_count;

    };

}

#endif
