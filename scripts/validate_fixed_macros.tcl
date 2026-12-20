# Validate an imported ODB without moving or rewriting any object.
read_db $::env(PPAPLACE_CHECK_ODB)
set macros 0
foreach inst [[ord::get_db_block] getInsts] {
    if {[[$inst getMaster] isBlock]} {
        incr macros
        set status [$inst getPlacementStatus]
        if {$status ni {LOCKED FIRM COVER}} {
            error "Macro [$inst getName] is not fixed: $status"
        }
    }
}
if {$macros == 0} {
    error "No macros found in the imported placement"
}
puts "Imported macros fixed: $macros; validation made no database changes."
