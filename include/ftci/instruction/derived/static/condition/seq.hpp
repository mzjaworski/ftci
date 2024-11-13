#ifndef FTCI_SEQ_HPP
#define FTCI_SEQ_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct SEQ: public instruction { // Some Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
