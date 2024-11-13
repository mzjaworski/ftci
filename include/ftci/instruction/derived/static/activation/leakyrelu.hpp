#ifndef FTCI_LEAKYRELU_HPP
#define FTCI_LEAKYRELU_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct LEAKYRELU: public instruction {
        explicit LEAKYRELU(const std::size_t ins_count = 1);
        void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
