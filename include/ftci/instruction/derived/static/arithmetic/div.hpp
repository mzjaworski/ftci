#ifndef FTCI_DIV_HPP
#define FTCI_DIV_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct DIV: public instruction {
        explicit DIV(const std::size_t ins_count = 1);
        void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
