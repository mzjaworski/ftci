#ifndef STD_HPP
#define STD_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct STD: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
