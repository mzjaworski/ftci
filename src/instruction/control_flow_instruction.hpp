#ifndef CONTROL_FLOW_INSTRUCTION_HPP
#define CONTROL_FLOW_INSTRUCTION_HPP

#include "instruction.hpp"

namespace mz::ftci::instruction {

    class control_flow_instruction: public instruction {
        protected:
            explicit control_flow_instruction(const size_t opcode_budget = 3): instruction(opcode_budget) {}

        public:
            ~control_flow_instruction() override = default;

            /**
            * safe_execute override for ControlFlowInstruction derived classes, it gets rid of program counter check to allow for arbitrary program jumps
            */
            void safe_execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
                // store expected program counter after execution
                const size_t expected_program_counter = ps->pc + this->opcode_cost();

                // verify that we have enough leftover opcodes to run this instruction
                if (expected_program_counter > opcodes.size())
                    throw mz::ftci::exception::program_halted(); // TODO do we really want to just halt?

                // increment instruction counter and run instruction
                ps->ic += 1; this->execute(ps, opcodes);

                // store program counter after execution
                const size_t actual_program_counter = ps->pc;

                // check if pc points to a valid address after control flow adjustment
                if (actual_program_counter > opcodes.size())
                    throw mz::ftci::exception::program_halted(); // TODO do we really want to just halt?

                // if no jump was performed we have to align instruction to its boundaries
                if (actual_program_counter < expected_program_counter)
                    ps->pc += expected_program_counter - actual_program_counter;
            }
    };

}

#endif
