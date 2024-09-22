#ifndef CONTROL_FLOW_INSTRUCTION_HPP
#define CONTROL_FLOW_INSTRUCTION_HPP

#include "instruction.hpp"

namespace mz::ftci::instruction {

    class control_flow_instruction: public instruction {
        protected:
            explicit control_flow_instruction(const size_t opcode_budget = 3);

        public:
            ~control_flow_instruction() override = default;

            /**
            * safe_execute override for ControlFlowInstruction derived classes, it gets rid of program counter check to allow for arbitrary program jumps
            */
            void safe_execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes);
    };

}

#endif
