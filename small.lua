-- Map <small> ... </small> in the Markdown source to a small LaTeX group,
-- and let long DOIs break after each slash.
function RawInline(el)
  if el.format == "html" and el.text == "<small>" then return pandoc.RawInline("latex", "{\\small\\sloppy ") end
  if el.format == "html" and el.text == "</small>" then return pandoc.RawInline("latex", "}") end
end
function RawBlock(el)
  if el.format == "html" and el.text:match("^<small>") then return pandoc.RawBlock("latex", "\\begingroup\\small\\sloppy") end
  if el.format == "html" and el.text:match("^</small>") then return pandoc.RawBlock("latex", "\\endgroup") end
end
function Str(el)
  if FORMAT:match("latex") and el.text:match("^doi:") then
    local t = el.text:gsub("([%%#&_{}%$])", "\\%1"):gsub("/", "/\\allowbreak{}"):gsub("%.", ".\\allowbreak{}")
    return pandoc.RawInline("latex", t)
  end
end
