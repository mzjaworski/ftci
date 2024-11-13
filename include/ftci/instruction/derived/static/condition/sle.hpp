#ifndef FTCI_SLE_HPP
#define FTCI_SLE_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct SLE: public instruction { // Some Less Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
