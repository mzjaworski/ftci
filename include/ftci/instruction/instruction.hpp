#ifndef INSTRUCTION_HPP
#define INSTRUCTION_HPP

#include "../interpreter/program_state.hpp"
#include "../exception/program_halted.hpp"
#include "../exception/inconsistent_state.hpp"

namespace mz::ftci::instruction {

    // Abstract base class for all instructions
    class instruction {
        protected:
            explicit instruction(const size_t opcode_budget = 3); // maximum allowed opcode count that can be consumed during execution of this instruction

        public:
            virtual ~instruction() = default;

            /**
            * Executes instruction safely meaning ensuring that externally it consumed exactly opcode_cost() opcodes
            */
            virtual void safe_execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes);

            /**
            * Maximum opcode budget allocated for this instruction
            */
            size_t opcode_cost() const;

        protected:
            virtual void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) = 0; // instruction logic that has to be implemented
            size_t _opcode_budget; // maximum allowed opcode count that can be consumed during execution of this instruction

    };

}

#endif //INSTRUCTION_HPP
