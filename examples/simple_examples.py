import torch
import py_ftci

def print_state(ps):
    print(f"PC = {ps.pc}")
    print(ps._ir.dump())
    print(ps._gpr.dump())
    print(ps._or.dump())

def test_1d():
    ctx = py_ftci.interpreter.context(8, 1)
    ctx.add_instruction(py_ftci.instruction.NOOP())          \
        .add_instruction(py_ftci.instruction.MOVIN())        \
        .add_instruction(py_ftci.instruction.MOVOUT())       \
        .add_instruction(py_ftci.instruction.MOVGP())        \
        .add_instruction(py_ftci.instruction.MOVCNS())       \
        .add_instruction(py_ftci.instruction.ADD())          \
        .add_instruction(py_ftci.instruction.SUB())          \
        .add_instruction(py_ftci.instruction.MUL())          \
        .add_instruction(py_ftci.instruction.HALT())

    opcodes = [
        0, 0, 0, 0,         # NOOP
        9, 0, 0, 0,         # NOOP
        1, 0, 0, 0,         # MOVIN GP[0] = IR[0; :]
        1, 1, 0, 0,         # MOVIN GP[1] = IR[0; :]
        1, 2, 10, 0,        # MOVIN GP[2] = IR[0; :]
        3, 5, 0, 0,         # MOVGP GP[5] = GP[0]
        4, 6, 3.233, 0,     # MOVCNS GP[6] = 3.233
        7, 3, 1, 2,         # MUL GP[3] = GP[1] * GP[2]
        5, 3, 3, 0,         # ADD GP[3] = GP[3] + GP[0]
        6, 3, 3, 6,         # SUB GP[3] = GP[3] - GP[6]
        2, 0, 3, 0,         # MOVOUT OR[0] = GP[3]
        8, 0, 0, 0          # HALT
    ]

    input = torch.arange(1, 11).to(torch.float64).unsqueeze(0)
    state = ctx.interpret(opcodes, input)

    print("1D CASE")
    print_state(state)

def test_jumps():
    ctx = py_ftci.interpreter.context(8, 1)
    ctx.add_instruction(py_ftci.instruction.NOOP())        \
        .add_instruction(py_ftci.instruction.MOVIN())      \
        .add_instruction(py_ftci.instruction.MOVOUT())     \
        .add_instruction(py_ftci.instruction.MOVGP())      \
        .add_instruction(py_ftci.instruction.MOVCNS())     \
        .add_instruction(py_ftci.instruction.ADD())        \
        .add_instruction(py_ftci.instruction.SUB())        \
        .add_instruction(py_ftci.instruction.MUL())        \
        .add_instruction(py_ftci.instruction.HALT())       \
        .add_instruction(py_ftci.instruction.JNE())        \
        .add_instruction(py_ftci.instruction.JE())         \
        .add_instruction(py_ftci.instruction.AGE())        \
        .add_instruction(py_ftci.instruction.SGE())

    opcodes = [
        0, 0, 0, 0,         # NOOP
        0, 0, 0, 0,         # NOOP
        1, 0, 0, 0,         # MOVIN GP[0] = IR[0; :]
        4, 1, 5, 0,         # MOVCNS GP[1] = 5
        4, 2, 15, 0,        # MOVCNS GP[2] = 15
        11, 0, 1, 0,        # GP[0] >= GP[1] -> CF = 1
        10, 18, 0, 0,       # CF = 1 -> PC = PC + 18
        11, 2, 0, 0,        # GP[2] >= GP[0] -> CF = 1
        10, 7, 0, 0,        # CF = 1 -> PC = PC + 7
        4, 2, 50, 0,        # MOVCNS GP[2] = 50
        8, 0, 0, 0          # HALT
    ]

    input = torch.arange(1, 11).to(torch.float64).unsqueeze(0)
    state = ctx.interpret(opcodes, torch.arange(1, 11))

    print("JUMP TEST")
    print_state(state)

def test_custom_instruction():

    class INV(py_ftci.instruction.instruction):

        def __init__(self):
            py_ftci.instruction.instruction.__init__(self)

        def execute(self, ps, opcodes): # runs 2nd
            destination = opcodes[0]
            source = opcodes[1]
            ps._gpr[destination].set_data(1.0 / ps._gpr[source].get_data())

        def update_index_range(self, ps, opcodes): # runs 1st
            destination = opcodes[0]
            source = opcodes[1]
            ps._gpr[destination].set_range(ps._gpr[source].get_range())

    ctx = py_ftci.interpreter.context(8, 1)
    ctx.add_instruction(py_ftci.instruction.NOOP())        \
        .add_instruction(py_ftci.instruction.MOVIN())      \
        .add_instruction(py_ftci.instruction.MOVOUT())     \
        .add_instruction(py_ftci.instruction.MOVGP())      \
        .add_instruction(py_ftci.instruction.MOVCNS())     \
        .add_instruction(py_ftci.instruction.ADD())        \
        .add_instruction(py_ftci.instruction.SUB())        \
        .add_instruction(py_ftci.instruction.MUL())        \
        .add_instruction(py_ftci.instruction.HALT())       \
        .add_instruction(INV())

    opcodes = [
        0, 0, 0, 0,         # NOOP
        0, 0, 0, 0,         # NOOP
        1, 0, 0, 0,         # MOVIN GP[0] = IR[0; :]
        1, 1, 0, 0,         # MOVIN GP[1] = IR[0; :]
        1, 2, 10, 0,        # MOVIN GP[2] = IR[0; :]
        3, 5, 0, 0,         # MOVGP GP[5] = GP[0]
        4, 6, 3.233, 0,     # MOVCNS GP[6] = 3.233
        7, 3, 1, 2,         # MUL GP[3] = GP[1] * GP[2]
        5, 3, 3, 0,         # ADD GP[3] = GP[3] + GP[0]
        6, 3, 3, 6,         # SUB GP[3] = GP[3] - GP[6]
        9, 3, 3, 0,         # INV GP[3] = 1.0 / GP[3]
        2, 0, 3, 0,         # MOVOUT OR[0] = GP[3]
        8, 0, 0, 0          # HALT
    ]

    input = torch.arange(1, 11).to(torch.float64).unsqueeze(0)
    state = ctx.interpret(opcodes, input)

    print("CUSTOM INSTRUCTION CASE")
    print_state(state)


if __name__ == "__main__":
    test_1d()
    test_jumps()
    test_custom_instruction()
