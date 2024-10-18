#ifndef LINEAR_HPP
#define LINEAR_HPP

#include "../../instruction.hpp"

namespace mz::ftci::instruction {

    struct LINEAR: public instruction {
        public:
            explicit LINEAR(const std::size_t in_reg = 2, const std::size_t out_reg = 2);
            void execute(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            void update_index_range(std::shared_ptr<mz::ftci::interpreter::program_state> ps, const std::span<const float>& opcodes) override;
            std::size_t memory_budget() const override;

        private:
            std::size_t in_reg;
            std::size_t out_reg;
            std::size_t bias_start_offset;
            std::size_t bias_end_offset;
    };

}

#endif
