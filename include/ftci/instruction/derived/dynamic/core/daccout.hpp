#ifndef FTCI_DACCOUT_HPP
#define FTCI_DACCOUT_HPP

#include "../../../instruction.hpp"

namespace mz::ftci::instruction {

    struct DACCOUT: public instruction {
        public:
            explicit DACCOUT(const std::size_t max_ins = 1);
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_statistics(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;

        private:
            std::size_t max_ins;
    };

}

#endif
