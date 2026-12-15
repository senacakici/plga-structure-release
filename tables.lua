-- Render pipe tables as plain booktabs tabulars (no longtable), so figures can float safely.
local function cell_latex(cell)
  local s = pandoc.write(pandoc.Pandoc(cell.contents), 'latex')
  s = s:gsub('\n+$', ''):gsub('\n', ' ')
  return s
end
function Table(tbl)
  if not FORMAT:match('latex') then return nil end
  local specs = {}
  for _, cs in ipairs(tbl.colspecs) do
    local w = cs[2]
    if type(w) == 'number' and w > 0 then
      table.insert(specs, string.format('>{\\raggedright\\arraybackslash}p{\\dimexpr %.3f\\linewidth-2\\tabcolsep\\relax}', w))
    else
      table.insert(specs, 'l')
    end
  end
  local lines = {'\\begin{center}', '\\begin{tabular}{@{}' .. table.concat(specs) .. '@{}}', '\\toprule'}
  local function add(row)
    local cs = {}
    for _, c in ipairs(row.cells) do table.insert(cs, cell_latex(c)) end
    table.insert(lines, table.concat(cs, ' & ') .. ' \\\\')
  end
  for _, row in ipairs(tbl.head.rows) do add(row) end
  table.insert(lines, '\\midrule')
  for _, body in ipairs(tbl.bodies) do for _, row in ipairs(body.body) do add(row) end end
  table.insert(lines, '\\bottomrule')
  table.insert(lines, '\\end{tabular}')
  table.insert(lines, '\\end{center}')
  return pandoc.RawBlock('latex', table.concat(lines, '\n'))
end
