param([Parameter(Mandatory=$true)][string]$DocumentPath,
      [Parameter(Mandatory=$true)][string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
$source = [IO.Path]::GetFullPath($DocumentPath)
$out = [IO.Path]::GetFullPath($OutputDirectory)
[void][IO.Directory]::CreateDirectory($out)
$word = $null
$doc = $null
try {
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($source, $false, $true)
    $doc.ActiveWindow.View.Type = 3
    $doc.Repaginate()
    $pages = $doc.ActiveWindow.Panes.Item(1).Pages
    Write-Output "pages=$($pages.Count)"
    for ($i=1; $i -le $pages.Count; $i++) {
        [byte[]]$bits = $pages.Item($i).EnhMetaFileBits
        $memory = [IO.MemoryStream]::new($bits, 0, $bits.Length)
        $emf = [Drawing.Imaging.Metafile]::new($memory)
        $height = [int](1250.0 * $emf.Height / $emf.Width)
        $bitmap = [Drawing.Bitmap]::new(1250, $height)
        $graphics = [Drawing.Graphics]::FromImage($bitmap)
        $graphics.Clear([Drawing.Color]::White)
        $graphics.DrawImage($emf, 0, 0, 1250, $height)
        $bitmap.Save((Join-Path $out "page-$i.png"), [Drawing.Imaging.ImageFormat]::Png)
        $graphics.Dispose()
        $bitmap.Dispose()
        $emf.Dispose()
        $memory.Dispose()
        Write-Output "page=$i"
    }
} finally {
    if ($null -ne $doc) { $doc.Close(0) }
    if ($null -ne $word) { $word.Quit() }
}
