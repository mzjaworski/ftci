#ifndef MEDIAN_HPP
#define MEDIAN_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct MEDIAN: public instruction {
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::vector<float>& opcodes) override;
    };

}

#endif
