#ifndef FTCI_ALT_HPP
#define FTCI_ALT_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct ALT: public instruction { // All Less Than
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
