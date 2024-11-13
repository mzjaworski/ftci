#ifndef FTCI_AGE_HPP
#define FTCI_AGE_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct AGE: public instruction { // All Greater Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };
}

#endif
