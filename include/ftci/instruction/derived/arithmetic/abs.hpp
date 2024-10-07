#ifndef ABS_HPP
#define ABS_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct ABS: public instruction {
        explicit ABS(const std::size_t mov_count = 1);
        void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
