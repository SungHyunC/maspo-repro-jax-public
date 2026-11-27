"""sim2sim: a JAX re-implementation of the JSBSim 1.3.0 flight dynamics used by HHMARL (F-16, A-4).

Modules
  consts    JSBSim unit constants (FGJSBBase) and WGS84 / ISA constants
  xmlparse  aircraft / engine XML -> plain-Python model description
  jfunc     JSBSim <function> trees and <table>s -> JAX callables (FGFunction / FGTable semantics)
  fdm       one JSBSim frame (FGFDMExec::Run model order) as a pure JAX function
"""
