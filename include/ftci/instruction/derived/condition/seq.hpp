#ifndef SEQ_HPP
#define SEQ_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct SEQ: public instruction { // Some Equal
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
