
def checkLocCode(loc):
   """
   AELUMA public bundle

   check_loc_code:
      updates location code, if needed in support of web services

   History:
      2017-02-02 Manoch: created
   """
   # web services expects '--' for blank location code
   updated_loc = loc.strip()
   if len(updated_loc) == 0:
      updated_loc = '--'
   return updated_loc
