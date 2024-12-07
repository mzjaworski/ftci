#ifndef FTCI_ACCIN_HPP
#define FTCI_ACCIN_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct ACCIN: public instruction {
        explicit ACCIN(const std::size_t ins_count = 1);
        void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
