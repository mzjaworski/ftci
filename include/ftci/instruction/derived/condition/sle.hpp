#ifndef SLE_HPP
#define SLE_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct SLE: public instruction { // Some Less Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
