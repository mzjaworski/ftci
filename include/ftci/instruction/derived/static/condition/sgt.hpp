#ifndef FTCI_SGT_HPP
#define FTCI_SGT_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct SGT: public instruction { // Some Greater Than
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
