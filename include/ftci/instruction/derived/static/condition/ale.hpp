#ifndef FTCI_ALE_HPP
#define FTCI_ALE_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct ALE: public instruction { // All Less Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
