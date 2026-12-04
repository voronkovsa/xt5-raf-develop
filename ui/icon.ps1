# Draws the application icon and writes win\app.ico and mac\AppIcon.icns. Run it after changing the drawing; both
# files are kept in the repository, so the builds do not need it.
# The picture: one 3 x 3 block of the X-Trans colour filter (green on the diagonals, which makes an X, red and blue
# between) on a dark tile. Every size is drawn on whole pixels, not scaled down from a big one.
# icon.ps1 [-Preview <file.png>]    also writes a sheet of all Windows sizes on a light and a dark background
param([string]$Preview)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName PresentationCore, WindowsBase

function Fill([string]$top, [string]$bottom) {
    $convert = [Windows.Media.ColorConverter]
    $brush = New-Object Windows.Media.LinearGradientBrush $convert::ConvertFromString($top), $convert::ConvertFromString($bottom), 90.0
    $brush.Freeze()
    $brush
}
$tile = Fill '#34363B' '#191A1D'
$rim = Fill '#40FFFFFF' '#00FFFFFF'
$green = Fill '#6FDD96' '#3DB56C'
$red = Fill '#FF7A5C' '#DE4B31'
$blue = Fill '#5C9DFA' '#2F6CD6'

# The margin, the side of a square and the space between two squares, in whole pixels, for a tile of $t pixels.
function Layout([int]$t) {
    switch ($t) {
        16 { return 1, 4, 1 }
        20 { return 3, 4, 1 }
        24 { return 2, 6, 1 }
        32 { return 5, 6, 2 }
        40 { return 6, 8, 2 }
        48 { return 6, 10, 3 }
    }
    $cell = [int][math]::Round($t * 6 / 32)
    $gap = [int][math]::Max(1, [math]::Round($t * 2 / 32))
    if (($t - 3 * $cell - 2 * $gap) % 2) { $cell-- }
    return (($t - 3 * $cell - 2 * $gap) / 2), $cell, $gap
}

function Draw($dc, [double]$x, [double]$y, [int]$t) {
    $pad, $cell, $gap = Layout $t
    $r = $t * 0.22
    $dc.DrawRoundedRectangle($tile, $null, (New-Object Windows.Rect $x, $y, $t, $t), $r, $r)
    if ($t -ge 40) {
        # a lighter upper edge
        $w = [math]::Max(1, $t / 128)
        $pen = New-Object Windows.Media.Pen $rim, $w
        $dc.DrawRoundedRectangle($null, $pen, (New-Object Windows.Rect ($x + $w / 2), ($y + $w / 2), ($t - $w), ($t - $w)), ($r - $w / 2), ($r - $w / 2))
    }
    $round = $cell * 0.18
    foreach ($j in 0..2) {
        foreach ($i in 0..2) {
            $at = New-Object Windows.Rect ($x + $pad + $i * ($cell + $gap)), ($y + $pad + $j * ($cell + $gap)), $cell, $cell
            if (($i + $j) % 2 -eq 0) { $dc.DrawRoundedRectangle($green, $null, $at, $round, $round); continue }
            # red and blue are smaller, so that the green ones read as an X
            $in = [math]::Max(1, [math]::Round($cell * 0.17))
            $at.Inflate(-$in, -$in)
            $brush = if ($j % 2 -eq 0) { $red } else { $blue }
            $dc.DrawRoundedRectangle($brush, $null, $at, ($round * 0.7), ($round * 0.7))
        }
    }
}

# A square picture of $n pixels with a tile of $t pixels in the middle.
function Picture([int]$n, [int]$t) {
    $visual = New-Object Windows.Media.DrawingVisual
    $dc = $visual.RenderOpen()
    Draw $dc (($n - $t) / 2) (($n - $t) / 2) $t
    $dc.Close()
    $bitmap = New-Object Windows.Media.Imaging.RenderTargetBitmap $n, $n, 96, 96, ([Windows.Media.PixelFormats]::Pbgra32)
    $bitmap.Render($visual)
    $bitmap.Freeze()
    , $bitmap
}

function Png($bitmap) {
    $encoder = New-Object Windows.Media.Imaging.PngBitmapEncoder
    $encoder.Frames.Add([Windows.Media.Imaging.BitmapFrame]::Create($bitmap))
    $stream = New-Object IO.MemoryStream
    $encoder.Save($stream)
    , $stream.ToArray()
}

# Windows: the tile fills the picture.
$sizes = 16, 20, 24, 32, 40, 48, 64, 256
$pngs = @($sizes | ForEach-Object { , (Png (Picture $_ $_)) })
$out = New-Object IO.MemoryStream
$write = New-Object IO.BinaryWriter $out
$write.Write([uint16]0); $write.Write([uint16]1); $write.Write([uint16]$sizes.Count)
$offset = 6 + 16 * $sizes.Count
foreach ($k in 0..($sizes.Count - 1)) {
    $write.Write([byte]($sizes[$k] % 256)); $write.Write([byte]($sizes[$k] % 256))      # 0 stands for 256
    $write.Write([byte]0); $write.Write([byte]0); $write.Write([uint16]1); $write.Write([uint16]32)
    $write.Write([uint32]$pngs[$k].Length); $write.Write([uint32]$offset)
    $offset += $pngs[$k].Length
}
$pngs | ForEach-Object { $write.Write([byte[]]$_) }
[IO.File]::WriteAllBytes("$PSScriptRoot\win\app.ico", $out.ToArray())

# macOS: the tile takes 824 of 1024, as the system's own icons do. Lengths in the file are big-endian.
function Big([int]$n) { $b = [BitConverter]::GetBytes([uint32]$n); [array]::Reverse($b); , $b }
$out = New-Object IO.MemoryStream
foreach ($entry in ('ic11', 32), ('ic12', 64), ('ic07', 128), ('ic13', 256), ('ic08', 256), ('ic14', 512), ('ic09', 512), ('ic10', 1024)) {
    $n = $entry[1]
    $png = Png (Picture $n (2 * [int][math]::Round($n * 824 / 2048)))
    $out.Write([Text.Encoding]::ASCII.GetBytes($entry[0]), 0, 4)
    $out.Write((Big ($png.Length + 8)), 0, 4)
    $out.Write($png, 0, $png.Length)
}
$file = [IO.File]::Create("$PSScriptRoot\mac\AppIcon.icns")
$file.Write([Text.Encoding]::ASCII.GetBytes('icns'), 0, 4)
$file.Write((Big ($out.Length + 8)), 0, 4)
$out.WriteTo($file)
$file.Close()

if ($Preview) {
    # every Windows size as it is, and the small ones four times larger, pixel by pixel
    $sheet = New-Object Windows.Media.ContainerVisual
    function Put($bitmap, [double]$x, [double]$y, [double]$scale) {
        $group = New-Object Windows.Media.DrawingGroup
        [Windows.Media.RenderOptions]::SetBitmapScalingMode($group, 'NearestNeighbor')
        $dc = $group.Open()
        $dc.DrawImage($bitmap, (New-Object Windows.Rect $x, $y, ($bitmap.PixelWidth * $scale), ($bitmap.PixelHeight * $scale)))
        $dc.Close()
        $visual = New-Object Windows.Media.DrawingVisual
        $dc = $visual.RenderOpen()
        $dc.DrawDrawing($group)
        $dc.Close()
        [void]$sheet.Children.Add($visual)
    }
    $back = New-Object Windows.Media.DrawingVisual
    $dc = $back.RenderOpen()
    $dc.DrawRectangle((Fill '#F3F3F3' '#F3F3F3'), $null, (New-Object Windows.Rect 0, 0, 1000, 330))
    $dc.DrawRectangle((Fill '#202020' '#202020'), $null, (New-Object Windows.Rect 0, 330, 1000, 330))
    $dc.Close()
    [void]$sheet.Children.Add($back)
    foreach ($y in 0, 330) {
        Put (Picture 256 256) 24 ($y + 37) 1
        $x = 304
        foreach ($n in 64, 48, 40, 32, 24, 20, 16) { Put (Picture $n $n) $x ($y + 37) 1; $x += $n + 16 }
        $x = 304
        foreach ($n in 48, 32, 24, 20, 16) { Put (Picture $n $n) $x ($y + 125) 4; $x += $n * 4 + 16 }
    }
    $bitmap = New-Object Windows.Media.Imaging.RenderTargetBitmap 1000, 660, 96, 96, ([Windows.Media.PixelFormats]::Pbgra32)
    $bitmap.Render($sheet)
    [IO.File]::WriteAllBytes($Preview, (Png $bitmap))
}
"wrote $PSScriptRoot\win\app.ico and $PSScriptRoot\mac\AppIcon.icns"
