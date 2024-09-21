#ifndef INSTRUCTION_HPP
#define INSTRUCTION_HPP

#include "../program_state.hpp"
#include "../exception/program_halted.hpp"
#include "../exception/inconsistent_state.hpp"

namespace mz::ftci::instruction {

    // Abstract base class for all instructions
    class instruction {
        protected:
            explicit instruction(const size_t opcode_budget = 3): _opcode_budget(opcode_budget) {}

        public:
            virtual ~instruction() = default;

            /**
            * Executes instruction safely meaning ensuring that externally it consumed exactly opcode_cost() opcodes
            */
            virtual void safe_execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const {

                // store expected program counter after execution
                const size_t expected_program_counter = ps->pc + this->opcode_cost();

                // verify that we have enough leftover opcodes to run this instruction
                if (expected_program_counter > opcodes.size())
                    throw mz::ftci::exception::program_halted(); // TODO do we really want to just halt?

                // increment instruction counter and run instruction
                ps->ic += 1; this->execute(ps, opcodes);

                // store program counter after execution
                const size_t actual_program_counter = ps->pc;

                // if actual program counter is greater than expected program counter we are in inconsistent state
                if (actual_program_counter > expected_program_counter)
                    throw mz::ftci::exception::inconsistent_state("Instruction consumed more opcodes than the allocated budget allows!");

                // move program counter to the correct place
                ps->pc += expected_program_counter - actual_program_counter;

            }

            /**
            * Maximum opcode budget allocated for this instruction
            */
            size_t opcode_cost() const {
                return _opcode_budget;
            }

        protected:
            virtual void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const = 0; // instruction logic that has to be implemented
            size_t _opcode_budget; // maximum allowed opcode count that can be consumed during execution of this instruction

    };

}

#endif //INSTRUCTION_HPP
