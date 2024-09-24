#ifndef COS_HPP
#define COS_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct COS: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
