#ifndef FTCI_BISYMINV_HPP
#define FTCI_BISYMINV_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct BISYMINV: public instruction { // inverse of bi-symmetric logarithm, for more information see: "A bi-symmetric log transformation for wide-range data" by John Beausire Wyatt Webber
        explicit BISYMINV(const std::size_t ins_count = 1);
        void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
        void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
    };

}

#endif
