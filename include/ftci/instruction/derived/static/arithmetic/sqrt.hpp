#ifndef FTCI_SQRT_HPP
#define FTCI_SQRT_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct SQRT: public instruction {
        explicit SQRT(const std::size_t ins_count = 1);
        void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
