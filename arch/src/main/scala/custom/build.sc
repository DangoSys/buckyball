import mill._
import $file.semicouple.debug.{build => debug_build}
import $file.semicouple.frontend.{build => frontend_build}
import $file.semicouple.gpdomain.{build => gpdomain_build}
import $file.semicouple.memdomain.{build => memdomain_build}

def sources = T.sources(
  Seq(
    PathRef(millSourcePath / os.RelPath("semicouple/memdomain/toddr/DmaPort.scala"))
  ) ++
  debug_build.sources() ++
  frontend_build.sources() ++
  gpdomain_build.sources() ++
  memdomain_build.sources()
)

def emitSources = T.sources(
  debug_build.emitSources() ++
  frontend_build.emitSources() ++
  gpdomain_build.emitSources() ++
  memdomain_build.emitSources()
)
