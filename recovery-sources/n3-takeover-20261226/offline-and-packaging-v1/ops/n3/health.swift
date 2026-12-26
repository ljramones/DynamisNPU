import Foundation
import Darwin

var pressure: Int32 = 0
var size = MemoryLayout<Int32>.size
let status = sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &size, nil, 0)
let thermal = ProcessInfo.processInfo.thermalState
let safe = status == 0 && pressure == 1 && (thermal == .nominal || thermal == .fair)
print("pressure=\(pressure) thermal=\(thermal.rawValue) queried=\(status == 0)")
exit(safe ? 0 : 3)
