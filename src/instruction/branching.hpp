#ifndef BRANCHING_HPP
#define BRANCHING_HPP

#include "control_flow_instruction.hpp"

namespace mz::ftci::instruction::branching {

    class JNE: public control_flow_instruction {
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const size_t offset = std::round(std::abs(opcodes[ps->pc++])); // allow only forward jumps as jumping backward requires enforcing instruction execution limits

            if (!ps->sr.condition_flag) {
                ps->pc += offset;
            }
        }
    };

    class JE: public control_flow_instruction {
        void execute(std::shared_ptr<mz::ftci::program_state> ps, const std::vector<float>& opcodes) const override {
            const size_t offset = std::round(std::abs(opcodes[ps->pc++])); // allow only forward jumps as jumping backward requires enforcing instruction execution limits

            if (ps->sr.condition_flag) {
                ps->pc += offset;
            }
        }
    };

}

#endif
