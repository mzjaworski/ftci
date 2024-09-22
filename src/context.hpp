#ifndef CONTEXT_HPP
#define CONTEXT_HPP

#include "exception/program_halted.hpp"
#include "instruction_set.hpp"
#include "program_state.hpp"

namespace mz::ftci {

    class context {
        public:
            context(const int32_t ir_count, const int32_t or_count, const int32_t gpr_count): ir_count(ir_count), or_count(or_count), gpr_count(gpr_count) {}

            context& add_instruction(std::unique_ptr<mz::ftci::instruction::instruction>&& instruction) {
                is.add_instruction(std::move(instruction));
                return *this;
            }

            // Execute the bytecode
            std::shared_ptr<program_state> interpret(const std::vector<float>& opcodes, const torch::Tensor& data) {

                // fetch all registered instructions
                const auto& instructions = is.supported_instructions();

                // verify that instruction set has at least one instruction
                if (instructions.empty())
                    throw std::runtime_error("instruction set is empty!");

                // find instruction consuming the most opcodes
                const auto widest_instruction_iterator = std::ranges::max_element(instructions,
                    [](const auto& lhs, const auto& rhs) -> bool { return lhs->opcode_cost() < rhs->opcode_cost(); });
                const size_t widest_instruction = (*widest_instruction_iterator)->opcode_cost();

                // initialize program state
                auto ps = std::make_shared<program_state>(
                    mz::ftci::storage::input_registers(ir_count, data),
                    mz::ftci::storage::output_registers(or_count, data),
                    mz::ftci::storage::general_purpose_registers(gpr_count, data),
                    mz::ftci::storage::status_registers(),
                    0, 0
                );

                // map program to instructions and remove dead code
                // TODO

                // execute program
                try {
                    while (ps->pc < opcodes.size()) {
                        // get next instruction
                        const auto opcode = opcodes[ps->pc++];
                        const auto& instruction = is[opcode];

                        // compute maximum expected program counter
                        const size_t expected_program_counter = ps->pc + instruction->opcode_cost();
                        const size_t alignment_boundary = ps->pc + widest_instruction;

                        // execute instruction
                        is[opcode]->safe_execute(ps, opcodes);

                        // check if pc after executing instruction is within its expected boundaries
                        // if it isn't jump was performed, as a result we can't/shouldn't ensure proper alignment
                        if (expected_program_counter >= ps->pc)
                            ps->pc += alignment_boundary - ps->pc;
                    }
                } catch (const mz::ftci::exception::program_halted&) {}

                // return final state
                return ps;
            }

        private:
            instruction_set is;
            int32_t ir_count;
            int32_t or_count;
            int32_t gpr_count;

    };

}

#endif
