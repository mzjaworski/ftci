#ifndef FTCI_LOG10_HPP
#define FTCI_LOG10_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct LOG10: public instruction {
        explicit LOG10(const std::size_t ins_count = 1);
        void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
