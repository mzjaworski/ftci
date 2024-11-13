#ifndef FTCI_AEQ_HPP
#define FTCI_AEQ_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct AEQ: public instruction { // All Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
