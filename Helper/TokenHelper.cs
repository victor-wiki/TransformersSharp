namespace TransformersSharp.Helper
{
    public class TokenHelper
    {
        public static List<(string key, List<string> values)> GetGroupedTokens(IEnumerable<string> tokens)
        {
            var result = new List<(string Key, List<string> Items)>();

            string currentKey = null;
            List<string> currentGroup = null;

            foreach (var token in tokens)
            {
                if (currentGroup == null || !Equals(token, currentKey))
                {
                    currentKey = token;
                    currentGroup = new List<string> { token };
                    result.Add((currentKey, currentGroup));
                }
                else
                {
                    currentGroup.Add(token);
                }
            }

            return result;
        }
    }
}
