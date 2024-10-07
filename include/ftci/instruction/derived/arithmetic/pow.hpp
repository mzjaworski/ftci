#ifndef POW_HPP
#define POW_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct POW: public instruction {
        explicit POW(const std::size_t mov_count = 1);
        void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
