import warp as wp

class CellType:
    AIR   = wp.uint8(0)
    FLUID = wp.uint8(1)
    SOLID = wp.uint8(2)
    FAB   = wp.uint8(3)