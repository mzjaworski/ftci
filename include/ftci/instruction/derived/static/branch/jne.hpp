#ifndef FTCI_JNE_HPP
#define FTCI_JNE_HPP

#include "../../../control_flow_instruction.hpp"

namespace mz::ftci::instruction {

    struct JNE: public control_flow_instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
