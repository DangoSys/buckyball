import mill._
import $file.^.^.^.^.^.settings

val ipRoot: os.Path = millSourcePath

trait Emitter extends settings.IpModule {
  override def moduleRoot = ipRoot
  override def mainClass  = Some("framework.generic.meta.Emit")
}

def sources = T.sources(
  Seq(
    PathRef(millSourcePath / os.RelPath("src/main/scala/Define.scala")),
    PathRef(millSourcePath / os.RelPath("src/main/scala/Executor.scala")),
    PathRef(millSourcePath / os.RelPath("src/main/scala/Meta.scala"))
  )
)

def emitSources = T.sources(
  Seq(
    PathRef(millSourcePath / os.RelPath("src/main/scala/Emit.scala"))
  )
)
