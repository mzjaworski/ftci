#ifndef BRANCHING_HPP
#define BRANCHING_HPP

#include "control_flow_instruction.hpp"

namespace mz::ftci::instruction::branching {

    struct JNE: public control_flow_instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

    struct JE: public control_flow_instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
