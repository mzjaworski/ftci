#ifndef MEMORY_REGISTER_HPP
#define MEMORY_REGISTER_HPP

#include <torch/torch.h>
#include <string>

namespace mz::ftci::storage {

    class memory_register {
        public:
            memory_register(const torch::Tensor& memory, const std::string& name);

            /**
             * Prints memory content of the register
             */
            void dump() const;

            /**
             * Updates memory of this register, this way we can use this class like torch::Tensor in many contexts
             * @param data
             */
            memory_register& operator=(const torch::Tensor& data);

            /**
             * Updates memory of this register, this way we can use this class like torch::Tensor in many contexts
             * @param data
             */
            memory_register& operator=(const memory_register& data);

            /**
             * casts register to its underlying memory, this way we can use this class like torch::Tensor in many contexts
             */
            operator torch::Tensor() const;

            /**
             * Getter for torch::Tensor (memory) data
             */
            const torch::Tensor& get_data() const;

            /**
             * Setter for torch::Tensor (memory) data
             * @param data
             */
            memory_register& set_data(const torch::Tensor& data);

            /**
             * Getter for valid data range data (indices)
             */
            const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& get_range() const;

            /**
             * Setter for valid data range data (indices)
             * @param data
             */
            memory_register& set_range(const std::tuple<std::vector<int64_t>, std::vector<int64_t>>& data);

        private:
            // core data
            torch::Tensor memory;
            std::string name;

            // stores valid range
            std::tuple<std::vector<int64_t>, std::vector<int64_t>> input_range;
            // TODO add interval arithmetic related types

    };

}

#endif
