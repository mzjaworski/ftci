//
// Copyright (C) 2026 Mateusz Jaworski
//
// Licensed under the GNU Affero General Public License v3.0 (AGPLv3),
// which can be found in the LICENSE.txt file.
//

#ifndef FTCI_REGISTER_GROUP_HPP
#define FTCI_REGISTER_GROUP_HPP

#include "memory_register.hpp"
#include <functional>

namespace mz::ftci::storage {

    /**
     * @brief stores one group of registers, such as input or working registers.
     *
     * register indices wrap modulo the group size. provide at least one
     * register in the group before indexing it.
     */
    class register_group {
        public:
            /**
             * @brief fills the group by repeatedly calling a register factory.
             * @param number_of_registers number of registers to create
             * @param factory_function function called once per register
             */
            explicit register_group(const size_t number_of_registers, const std::function<memory_register()>& factory_function);
            /**
             * @brief copies the group and clones its register tensors.
             * @param other group to copy in register order
             */
            register_group(const register_group& other);
            /// supports destruction through a register group pointer.
            virtual ~register_group() = default;

            /**
             * @brief replaces the group with copies of another group's registers.
             * @param other group to copy
             * @return this group
             */
            register_group& operator=(const register_group& other);

            /**
             * @brief returns the register at the wrapped index.
             * @param index register index before wrapping
             * @return mutable reference to the selected register
             */
            memory_register& operator[](const size_t index);

            /**
             * @brief rounds the absolute value to the nearest integer before indexing.
             * @param index operand that selects a register
             * @return mutable reference to the selected register after wrapping
             */
            memory_register& operator[](const std::floating_point auto index) {
                const size_t casted_index = std::round(std::abs(index));
                return (*this)[casted_index];
            }

            /**
             * @brief returns the group's registers in index order.
             * @return reference to the register vector
             */
            const std::vector<memory_register>& get_all() const;

            /**
             * @brief formats the registers as text.
             * @return the formatted contents of each register in index order
             */
            std::string dump() const;

        protected:
            std::vector<memory_register> registers; ///< register storage in index order

    };

}

#endif
